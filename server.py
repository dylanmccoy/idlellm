"""OpenAI-compatible local LLM proxy with persistent queuing and Windows resource governance."""

from __future__ import annotations

import argparse
import asyncio
import hmac
import json
import logging
import os
import signal
import sys
import threading
import time
import webbrowser
from typing import Any

import aiohttp
from aiohttp import web
import yaml

from coding_context import CODING_CONTEXTS
from governor import ResourceGovernor
from model_registry import ModelPolicyError, ModelRegistry
from queue_db import IdempotencyConflictError, QueueDB, QueueJob

log = logging.getLogger("idlellm.server")


class StreamStatsTap:
    """Collect llama-server's final timings/usage from SSE bytes relayed to a client."""

    def __init__(self) -> None:
        self._partial = b""
        self._usage: dict[str, Any] | None = None
        self._timings: dict[str, Any] | None = None

    def feed(self, chunk: bytes) -> None:
        *lines, self._partial = (self._partial + chunk).split(b"\n")
        for line in lines:
            # Cheap pre-filter: only the last events normally carry stats.
            if not line.startswith(b"data:") or (b'"timings"' not in line and b'"usage"' not in line):
                continue
            try:
                event = json.loads(line[len(b"data:"):])
            except ValueError:
                continue
            if isinstance(event, dict):
                if isinstance(event.get("usage"), dict):
                    self._usage = event["usage"]
                if isinstance(event.get("timings"), dict):
                    self._timings = event["timings"]

    def response_data(self) -> dict[str, Any]:
        """Return stats shaped like a non-streaming response body.

        llama-server only streams `usage` when the client sets include_usage, but always
        sends timings, so derive the counts rather than alter the client's request.
        """
        usage = self._usage
        t = self._timings or {}
        if usage is None and "prompt_n" in t and "predicted_n" in t:
            cached = t.get("cache_n", 0)
            prompt = cached + t["prompt_n"]
            usage = {
                "prompt_tokens": prompt,
                "completion_tokens": t["predicted_n"],
                "total_tokens": prompt + t["predicted_n"],
                "prompt_tokens_details": {"cached_tokens": cached},
            }
        return {"usage": usage, "timings": self._timings}


DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>idlellm</title>
<style>
  body { font-family: system-ui, -apple-system, sans-serif; background: #0f1117; color: #e6edf3; margin: 0; padding: 24px; }
  .wrap { max-width: 900px; margin: 0 auto; }
  h1 { margin: 0 0 16px; font-size: 22px; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 12px; margin-bottom: 18px; }
  .card { background: #161b22; border: 1px solid #30363d; border-radius: 10px; padding: 14px; }
  .label { color: #8b949e; font-size: 12px; text-transform: uppercase; letter-spacing: .04em; }
  .val { font-size: 20px; font-weight: 600; margin-top: 4px; }
  .sub { color: #8b949e; font-size: 12px; margin-top: 4px; }
  .btns { display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 18px; }
  button { background: #21262d; color: #e6edf3; border: 1px solid #30363d; border-radius: 8px; padding: 8px 14px; cursor: pointer; font-weight: 500; }
  button:hover { background: #30363d; }
  button.active { background: #1f6feb; border-color: #388bfd; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid #21262d; }
  th { color: #8b949e; font-weight: 500; }
  .pill { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 600; }
  .st-full { background: #1b4721; color: #56d364; }
  .st-coding { background: #14355e; color: #79c0ff; }
  .st-low { background: #4d3800; color: #e3b341; }
  .st-paused { background: #491a1c; color: #ff7b72; }
</style>
</head>
<body>
<div class="wrap">
  <h1>idlellm</h1>
  <div class="btns" id="modeBtns">
    <button onclick="setMode('auto')" data-mode="auto">Auto</button>
    <button onclick="setMode('coding')" data-mode="coding">Coding</button>
    <button onclick="setMode('full')" data-mode="full">Force Full (GPU)</button>
    <button onclick="setMode('low')" data-mode="low">Force Low (4B CPU)</button>
    <button onclick="setMode('paused')" data-mode="paused">Pause &amp; Free VRAM</button>
  </div>
  <div class="grid">
    <div class="card"><div class="label">Effective State</div><div class="val" id="state">-</div><div class="sub" id="reason">-</div></div>
    <div class="card"><div class="label">Loaded Model</div><div class="val" id="model">-</div><div class="sub" id="idle">-</div></div>
    <div class="card"><div class="label">RTX 3090 VRAM</div><div class="val" id="vram">-</div><div class="sub" id="gpu">-</div></div>
    <div class="card"><div class="label">Queue</div><div class="val" id="qstats">-</div><div class="sub" id="endpoint">http://127.0.0.1:8080/v1</div></div>
  </div>
  <div class="card">
    <div class="label" style="margin-bottom:8px;">Recent Jobs</div>
    <table>
      <thead><tr><th>ID</th><th>Status</th><th>Model</th><th>Attempts</th><th>Error</th></tr></thead>
      <tbody id="jobs"></tbody>
    </table>
  </div>
</div>
<script>
function adminHeaders(extra = {}) {
  const token = localStorage.getItem('idlellm_admin_token');
  return token ? { ...extra, 'X-Admin-Token': token } : extra;
}
async function setMode(mode) {
  await fetch('/control/mode', {method:'POST', headers: adminHeaders({'Content-Type':'application/json'}), body: JSON.stringify({override: mode})});
  refresh();
}
let refreshing = false;
async function refresh() {
  if (refreshing) return;  // A slow answer must not pile up requests.
  refreshing = true;
  try {
    const [sResp, jResp] = await Promise.all([fetch('/control/status', {headers: adminHeaders()}), fetch('/queue/jobs?limit=15')]);
    if (sResp.status === 401) {
      document.getElementById('state').textContent = 'Auth required';
      document.getElementById('reason').textContent = 'Set admin token in localStorage.idlellm_admin_token';
      return;
    }
    const s = await sResp.json();
    const j = await jResp.json();
    const stEl = document.getElementById('state');
    stEl.innerHTML = `<span class="pill st-${s.effective_state}">${s.effective_state.toUpperCase()}</span> <small style="font-size:12px;color:#8b949e">(${s.override})</small>`;
    document.getElementById('reason').textContent = s.state_reason;
    const context = s.active_coding_context ? ' · ' + s.active_coding_context.toUpperCase() : '';
    document.getElementById('model').textContent = (s.loaded_model || 'Unloaded') + context;
    document.getElementById('idle').textContent = `User idle: ${Math.round(s.metrics.idle_seconds)}s`;
    document.getElementById('vram').textContent = `${s.metrics.vram_used_mb} / ${s.metrics.vram_total_mb} MB`;
    document.getElementById('gpu').textContent = `GPU ${s.metrics.gpu_util_percent}% | ${s.metrics.gpu_power_w.toFixed(0)}W | Ext VRAM ${s.metrics.external_vram_mb} MB`;
    document.getElementById('qstats').textContent = `${s.queue.queued} queued / ${s.queue.running} running`;
    document.querySelectorAll('#modeBtns button').forEach(b => b.classList.toggle('active', b.dataset.mode === s.override));
    const tbody = document.getElementById('jobs');
    tbody.innerHTML = j.jobs.map(x => `<tr><td>${x.id.slice(0,8)}</td><td>${x.status}</td><td>${x.model_requested}</td><td>${x.attempts}</td><td>${x.error || ''}</td></tr>`).join('');
  } catch (e) {
  } finally {
    refreshing = false;
  }
}
refresh();
setInterval(refresh, 2000);
</script>
</body>
</html>
"""


class LocalAIProxy:
    """Coordinates HTTP API, SQLite queue workers, and ResourceGovernor."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg = cfg
        self.db = QueueDB(cfg["server"]["db_path"])
        self.governor = ResourceGovernor(cfg)
        self.model_registry = ModelRegistry(cfg)
        self._stop_event = asyncio.Event()
        self._work_event = asyncio.Event()
        self._job_waiters: dict[str, asyncio.Event] = {}
        self._stream_waiters: dict[str, tuple[asyncio.Future[None], web.StreamResponse]] = {}
        self._current_job_id: str | None = None
        self._current_job_task: asyncio.Task[None] | None = None

    def _wake_waiter(self, job_id: str) -> None:
        waiter = self._job_waiters.pop(job_id, None)
        if waiter is not None:
            waiter.set()

    def _classify_preemption_reason(self) -> str:
        reason = (self.governor.state_reason or "").lower()
        if "manual override (paused)" in reason:
            return "manual_pause"
        if "heavy gpu" in reason or "cooling down" in reason:
            return "preempted_heavy_gpu"
        if "blocked app" in reason:
            return "blocked_app"
        if "active desktop" in reason:
            return "active_desktop"
        return "preempted_by_governor"

    def _abort_if_current(self, job_id: str) -> None:
        if self._current_job_id == job_id and self._current_job_task is not None and not self._current_job_task.done():
            self.governor.backend.abort_hint()
            self._current_job_task.cancel()

    def notify_work(self) -> None:
        self._work_event.set()

    def build_app(self) -> web.Application:
        app = web.Application(client_max_size=32 * 1024 * 1024)
        app.router.add_get("/", self.handle_dashboard)
        app.router.add_get("/health", self.handle_health)
        app.router.add_get("/capabilities", self.handle_capabilities)
        app.router.add_get("/v1/models", self.handle_models)
        app.router.add_post("/v1/chat/completions", self.handle_chat_completions)
        app.router.add_post("/queue/submit", self.handle_queue_submit)
        app.router.add_get("/queue/jobs", self.handle_queue_list)
        app.router.add_get("/queue/jobs/{job_id}", self.handle_queue_get)
        app.router.add_delete("/queue/jobs/{job_id}", self.handle_queue_cancel)
        app.router.add_delete("/queue/groups/{group_id}", self.handle_queue_cancel_group)
        app.router.add_get("/control/status", self.handle_status)
        app.router.add_post("/control/mode", self.handle_set_mode)
        app.on_startup.append(self.on_startup)
        app.on_cleanup.append(self.on_cleanup)
        return app

    async def on_startup(self, app: web.Application) -> None:
        self._warm_cache_task = asyncio.create_task(
            asyncio.to_thread(self.model_registry.warm_cache),
            name="warm_model_cache",
        )
        self._governor_task = asyncio.create_task(self.governor_loop(), name="governor_loop")
        self._worker_task = asyncio.create_task(self.worker_loop(), name="worker_loop")

    async def on_cleanup(self, app: web.Application) -> None:
        self._stop_event.set()
        self._work_event.set()
        for task in (self._governor_task, self._worker_task, self._warm_cache_task):
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        self.governor.close()
        self.db.close()

    def _has_work(self) -> bool:
        # A request pinned to the CPU model must not keep the GPU warm.
        primary_only = self.governor.override == "coding" or (
            self.governor.override == "auto"
            and self.cfg["governor"].get("browsing_behavior", "paused") == "paused"
            and os.path.exists(self.cfg["models"]["idle"]["path"])
        )
        exclude = self.cfg["models"]["low"]["alias"] if primary_only else None
        return self.db.has_work(exclude_queued_alias=exclude)

    async def governor_loop(self) -> None:
        interval = self.cfg["governor"].get("poll_interval_seconds", 3)
        while not self._stop_event.is_set():
            try:
                await self.governor.reconcile(self._has_work(), job_running=self._current_job_id is not None)
            except Exception as exc:
                log.exception("Governor loop error: %s", exc)
            await self.governor.wait_for_state_change(timeout=interval)

    async def worker_loop(self) -> None:
        while not self._stop_event.is_set():
            stats = self.db.stats()
            if stats["queued"] == 0:
                self._work_event.clear()
                try:
                    await asyncio.wait_for(self._work_event.wait(), timeout=2.0)
                except asyncio.TimeoutError:
                    pass
                continue

            ready = await self.governor.reconcile(queue_has_work=self._has_work())
            if not ready:
                await self.governor.wait_for_state_change(timeout=2.0)
                continue

            queued = self.db.list_queued_jobs()
            if self.governor.override == "coding":
                # Stable sort keeps priority/FIFO within each group. Include both
                # kinds of live Chat Completions clients ahead of async jobs.
                queued.sort(key=lambda j: j.id not in self._job_waiters and j.id not in self._stream_waiters)
            job = None
            for candidate in queued:
                action, reason = self.model_registry.check_dispatch_eligibility(
                    model_policy=candidate.model_policy,
                    resolved_model=candidate.resolved_model,
                    model_revision=candidate.model_revision,
                    active_alias=self.governor.active_alias,
                )
                if action == "fail_missing":
                    self.db.mark_failed(
                        candidate.id,
                        reason or "model_revision_missing",
                        error_code="model_revision_missing",
                        error_retryable=False,
                    )
                    self._wake_waiter(candidate.id)
                    continue
                if action == "run":
                    job = self.db.claim_job(candidate.id)
                    if job is not None:
                        break
            if job is None:
                self._work_event.clear()
                work_wait = asyncio.create_task(self._work_event.wait())
                state_wait = asyncio.create_task(self.governor.wait_for_state_change(timeout=1.0))
                done, pending = await asyncio.wait(
                    (work_wait, state_wait),
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for p in pending:
                    p.cancel()
                continue

            self._current_job_id = job.id
            task = asyncio.create_task(self._execute_job(job), name=f"job-{job.id[:8]}")
            self._current_job_task = task
            try:
                await task
            except asyncio.CancelledError:
                if self._stop_event.is_set():
                    raise
                self.db.mark_cancelled(job.id, "cancelled while running")
            finally:
                self._current_job_task = None
                self._current_job_id = None
                current = self.db.get_job(job.id)
                # Wake synchronous waiters ONLY on terminal outcomes (never on requeue).
                if current is None or current.status in ("completed", "failed", "cancelled"):
                    self._wake_waiter(job.id)

    def _queue_wait_timeout(self) -> float:
        return self.cfg["queue"].get(
            "queue_wait_timeout_seconds",
            self.cfg["queue"].get("request_timeout_seconds", 1800),
        )

    @staticmethod
    async def _emit_stream_error(resp: web.StreamResponse, code: str, message: str) -> None:
        err_event = {
            "error": {
                "code": code,
                "message": message,
                "retryable": False,
            }
        }
        try:
            await resp.write(f"data: {json.dumps(err_event)}\n\n".encode("utf-8"))
            await resp.write_eof()
        except Exception:
            pass

    async def _execute_job(self, job: QueueJob) -> None:
        srv_cfg = self.cfg["server"]
        exec_timeout = self.cfg["queue"].get("execution_timeout_seconds", 600)
        url = f"http://{srv_cfg['backend_host']}:{srv_cfg['backend_port']}{job.endpoint}"
        payload = dict(job.payload)
        target_model = job.resolved_model or self.governor.active_alias
        # Read now: a pause or mode change can clear it before the reply is recorded.
        active_profile = self.governor.active_profile
        if target_model:
            payload["model"] = target_model

        attempt_fp = None
        if target_model:
            _, m_cfg = self.model_registry.find_profile_by_alias(target_model)
            if m_cfg and m_cfg.get("path"):
                fp = self.model_registry.get_cached_fingerprint(m_cfg["path"], compute_if_missing=False)
                if fp is not None:
                    attempt_fp = json.dumps(fp, sort_keys=True)

        attempt_id = self.db.record_attempt_start(
            job.id,
            job.attempts,
            model_revision=job.model_revision,
            artifact_fingerprint=attempt_fp,
            runtime_build=self.model_registry.runtime_build,
        )
        t0 = time.monotonic()

        stream_entry = self._stream_waiters.get(job.id)
        if stream_entry is not None:
            await self._execute_stream_attempt(
                job, attempt_id, url, payload, exec_timeout, stream_entry, t0, active_profile
            )
            return
        await self._execute_non_stream_attempt(job, attempt_id, url, payload, exec_timeout, t0, active_profile)

    async def _execute_stream_attempt(
        self,
        job: QueueJob,
        attempt_id: int,
        url: str,
        payload: dict[str, Any],
        exec_timeout: float,
        stream_entry: tuple[asyncio.Future[None], web.StreamResponse],
        started_monotonic: float,
        active_profile: str | None,
    ) -> None:
        done_future, resp = stream_entry
        payload["stream"] = True
        bytes_emitted = False
        stats = StreamStatsTap()
        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    url,
                    json=payload,
                    # Bound silence, not length: a stream still producing output is healthy.
                    timeout=aiohttp.ClientTimeout(total=None, sock_read=exec_timeout),
                ) as backend_resp:
                    if backend_resp.status != 200:
                        err_text = await backend_resp.text()
                        failed = self.db.mark_failed(
                            job.id,
                            f"backend HTTP {backend_resp.status}: {err_text}",
                            error_code="backend_http_error",
                            error_retryable=False,
                        )
                        self.db.record_attempt_end(
                            attempt_id,
                            "failed" if failed else "cancelled",
                            error_code="backend_http_error" if failed else "cancelled",
                            error_message=err_text,
                        )
                        if not done_future.done():
                            done_future.set_exception(RuntimeError(err_text))
                        return
                    async for chunk in backend_resp.content.iter_any():
                        bytes_emitted = True
                        stats.feed(chunk)
                        await resp.write(chunk)
                    await resp.write_eof()
                    prov = self.model_registry.build_provenance(
                        model_alias=payload.get("model"),
                        model_revision=job.model_revision,
                        active_profile=active_profile,
                        payload=payload,
                        backend_mode=self.governor.backend.mode,
                        duration_ms=(time.monotonic() - started_monotonic) * 1000.0,
                        response_data=stats.response_data(),
                    )
                    completed = self.db.mark_completed(job.id, {"streamed": True}, provenance=prov)
                    self.db.record_attempt_end(
                        attempt_id,
                        "completed" if completed else "cancelled",
                        timings=prov.get("timings"),
                        token_counts=prov.get("token_counts"),
                    )
                    if not done_future.done():
                        done_future.set_result(None)
                    return
        except asyncio.CancelledError:
            self.db.mark_cancelled(job.id, "cancelled while streaming")
            self.db.record_attempt_end(attempt_id, "cancelled", error_code="cancelled")
            await self._emit_stream_error(resp, "cancelled", "Job cancelled while streaming")
            if not done_future.done():
                done_future.set_result(None)
            raise
        except Exception as exc:
            if self.governor.effective_state == "paused":
                wait_reason = self._classify_preemption_reason()
                if bytes_emitted:
                    await self._emit_stream_error(
                        resp,
                        "stream_interrupted",
                        f"Stream interrupted after output began ({wait_reason})",
                    )
                    failed = self.db.mark_failed(
                        job.id,
                        f"stream interrupted after bytes emitted ({wait_reason})",
                        error_code="stream_interrupted",
                        error_retryable=False,
                    )
                    self.db.record_attempt_end(
                        attempt_id,
                        "failed" if failed else "cancelled",
                        error_code="stream_interrupted" if failed else "cancelled",
                        error_message=str(exc),
                    )
                    if not done_future.done():
                        done_future.set_exception(exc)
                    return

                requeued = self.db.requeue(
                    job.id,
                    "preempted before stream output",
                    wait_reason=wait_reason,
                )
                if requeued:
                    self.db.record_attempt_end(attempt_id, "preempted", error_code=wait_reason, error_message=str(exc))
                    # Keep done_future unresolved so the streaming waiter survives retry.
                    return
                self.db.mark_cancelled(job.id, "cancelled during preemption")
                self.db.record_attempt_end(attempt_id, "cancelled", error_code="cancelled")
                await self._emit_stream_error(resp, "cancelled", "Job cancelled during preemption")
                if not done_future.done():
                    done_future.set_result(None)
                return

            code = "stream_interrupted" if bytes_emitted else "backend_error"
            message = str(exc) or type(exc).__name__
            if isinstance(exc, asyncio.TimeoutError):
                message = f"backend sent no data for {exec_timeout:g}s"
            if bytes_emitted:
                await self._emit_stream_error(resp, code, message)
            failed = self.db.mark_failed(job.id, message, error_code=code, error_retryable=False)
            self.db.record_attempt_end(
                attempt_id,
                "failed" if failed else "cancelled",
                error_code=code if failed else "cancelled",
                error_message=message,
            )
            if not done_future.done():
                done_future.set_exception(exc)

    async def _execute_non_stream_attempt(
        self,
        job: QueueJob,
        attempt_id: int,
        url: str,
        payload: dict[str, Any],
        exec_timeout: float,
        started_monotonic: float,
        active_profile: str | None,
    ) -> None:
        payload["stream"] = False
        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    url,
                    json=payload,
                    timeout=aiohttp.ClientTimeout(total=exec_timeout),
                ) as backend_resp:
                    text = await backend_resp.text()
                    if backend_resp.status == 200:
                        data = json.loads(text)
                        prov = self.model_registry.build_provenance(
                            model_alias=payload.get("model"),
                            model_revision=job.model_revision,
                            active_profile=active_profile,
                            payload=payload,
                            backend_mode=self.governor.backend.mode,
                            duration_ms=(time.monotonic() - started_monotonic) * 1000.0,
                            response_data=data,
                        )
                        completed = self.db.mark_completed(job.id, data, provenance=prov)
                        self.db.record_attempt_end(
                            attempt_id,
                            "completed" if completed else "cancelled",
                            timings=prov.get("timings"),
                            token_counts=prov.get("token_counts"),
                        )
                        return
                    failed = self.db.mark_failed(
                        job.id,
                        f"backend HTTP {backend_resp.status}: {text}",
                        error_code="backend_http_error",
                        error_retryable=False,
                    )
                    self.db.record_attempt_end(
                        attempt_id,
                        "failed" if failed else "cancelled",
                        error_code="backend_http_error" if failed else "cancelled",
                        error_message=text,
                    )
        except asyncio.CancelledError:
            self.db.mark_cancelled(job.id, "cancelled while running")
            self.db.record_attempt_end(attempt_id, "cancelled", error_code="cancelled")
            raise
        except Exception as exc:
            # If the governor stopped llama-server mid-job (e.g. game started), requeue cleanly
            # without consuming failure retry budget.
            if self.governor.effective_state == "paused":
                wait_reason = self._classify_preemption_reason()
                requeued = self.db.requeue(
                    job.id,
                    f"preempted by resource governor ({wait_reason})",
                    wait_reason=wait_reason,
                )
                if requeued:
                    log.info("Job %s preempted (%s); returning to queue.", job.id[:8], wait_reason)
                    self.db.record_attempt_end(attempt_id, "preempted", error_code=wait_reason, error_message=str(exc))
                else:
                    log.info("Job %s was cancelled during preemption.", job.id[:8])
                    self.db.mark_cancelled(job.id, "cancelled during preemption")
                    self.db.record_attempt_end(attempt_id, "cancelled", error_code="cancelled")
                return

            message = str(exc) or type(exc).__name__
            if isinstance(exc, asyncio.TimeoutError):
                message = f"execution timed out after {exec_timeout:g}s"
            self.db.record_attempt_end(attempt_id, "failed", error_code="backend_error", error_message=message)
            failure_count = self.db.count_failure_attempts(job.id)
            max_retries = self.cfg["queue"].get("max_retries", 1)
            if failure_count <= max_retries:
                requeued = self.db.requeue(job.id, message, wait_reason="retry_backoff")
                if requeued:
                    log.warning("Job %s transient error (%s); requeuing (failure %d/%d).", job.id[:8], message, failure_count, max_retries)
                else:
                    self.db.mark_cancelled(job.id, "cancelled during retry")
            else:
                self.db.mark_failed(job.id, message, error_code="backend_error", error_retryable=True)

    async def handle_dashboard(self, request: web.Request) -> web.Response:
        return web.Response(text=DASHBOARD_HTML, content_type="text/html")

    async def handle_health(self, request: web.Request) -> web.Response:
        return web.json_response({"status": "ok", "state": self.governor.effective_state})

    async def handle_models(self, request: web.Request) -> web.Response:
        now = int(time.time())
        models = [
            {"id": "auto", "object": "model", "created": now, "owned_by": "idlellm"},
            {
                "id": self.cfg["models"]["idle"]["alias"],
                "object": "model",
                "created": now,
                "owned_by": "idlellm",
            },
            {
                "id": self.cfg["models"]["low"]["alias"],
                "object": "model",
                "created": now,
                "owned_by": "idlellm",
            },
        ]
        return web.json_response({"object": "list", "data": models})

    async def handle_chat_completions(self, request: web.Request) -> web.StreamResponse:
        try:
            payload = await request.json()
        except Exception:
            return web.json_response({"error": "Invalid JSON body"}, status=400)

        model_req = str(payload.get("model") or self.cfg["queue"].get("default_profile", "auto"))
        priority = int(request.headers.get("X-Queue-Priority", "0"))
        is_stream = bool(payload.get("stream", False))

        try:
            resolved = self.model_registry.resolve_policy(model_req, None)
        except ModelPolicyError as exc:
            return web.json_response(
                {"error": {"code": exc.code, "message": str(exc)}},
                status=exc.status,
            )

        job = self.db.enqueue(
            endpoint="/v1/chat/completions",
            payload=payload,
            model_requested=model_req,
            priority=priority,
            model_policy={"mode": resolved.mode} if resolved.mode != "auto" else None,
            resolved_model=resolved.resolved_model,
            model_revision=resolved.model_revision,
        )

        if is_stream:
            resp = web.StreamResponse(
                status=200,
                headers={
                    "Content-Type": "text/event-stream",
                    "Cache-Control": "no-cache",
                    "X-Queue-Job-Id": job.id,
                },
            )
            await resp.prepare(request)
            done_future: asyncio.Future[None] = asyncio.get_running_loop().create_future()
            self._stream_waiters[job.id] = (done_future, resp)
            self.notify_work()
            try:
                while not done_future.done():
                    await asyncio.wait((done_future,), timeout=self._queue_wait_timeout())
                    # The queue limit covers waiting only, never a stream already running.
                    if not done_future.done() and self._current_job_id != job.id:
                        self.db.request_cancel(job.id, "queue wait timeout")
                        await self._emit_stream_error(resp, "queue_timeout", "Timed out waiting in idlellm queue")
                        break
                if done_future.done():
                    done_future.exception()  # Already reported to the client by the worker.
            except (Exception, asyncio.CancelledError):
                pass
            finally:
                self._stream_waiters.pop(job.id, None)
            return resp

        waiter = asyncio.Event()
        self._job_waiters[job.id] = waiter
        self.notify_work()

        try:
            await asyncio.wait_for(waiter.wait(), timeout=self._queue_wait_timeout())
        except asyncio.TimeoutError:
            self._job_waiters.pop(job.id, None)
            self.db.request_cancel(job.id, "queue wait timeout")
            self._abort_if_current(job.id)
            return web.json_response(
                {"error": {"message": "Timed out waiting in idlellm queue", "job_id": job.id}},
                status=504,
            )

        done_job = self.db.get_job(job.id)
        if done_job is None or done_job.status != "completed" or done_job.result is None:
            err = done_job.error if done_job else "job missing"
            return web.json_response(
                {"error": {"message": err or "execution failed", "job_id": job.id}},
                status=502,
            )
        return web.json_response(done_job.result)

    async def handle_queue_submit(self, request: web.Request) -> web.Response:
        try:
            body = await request.json()
        except Exception:
            return web.json_response({"error": "Invalid JSON body"}, status=400)

        if not isinstance(body, dict):
            return web.json_response({"error": "Request body must be a JSON object"}, status=400)

        payload = body.get("payload") if "payload" in body else body
        if not isinstance(payload, dict):
            return web.json_response({"error": "payload must be a JSON object"}, status=400)

        raw_priority = body.get("priority", 0)
        if isinstance(raw_priority, bool):
            return web.json_response({"error": "priority must be an integer"}, status=400)
        try:
            priority = int(raw_priority)
        except (TypeError, ValueError):
            return web.json_response({"error": "priority must be an integer"}, status=400)

        raw_client = body.get("client", "legacy")
        if raw_client is not None and not isinstance(raw_client, str):
            return web.json_response({"error": "client must be a string"}, status=400)
        client = raw_client or "legacy"

        for field_name in ("task", "group_id", "idempotency_key"):
            val = body.get(field_name)
            if val is not None and not isinstance(val, str):
                return web.json_response({"error": f"{field_name} must be a string"}, status=400)

        task = body.get("task")
        group_id = body.get("group_id")
        idempotency_key = body.get("idempotency_key")
        if isinstance(idempotency_key, str) and not idempotency_key.strip():
            return web.json_response({"error": "idempotency_key must not be empty"}, status=400)

        model_policy = body.get("model_policy")
        if model_policy is not None and not isinstance(model_policy, dict):
            return web.json_response({"error": "model_policy must be a JSON object"}, status=400)

        model_req = str(payload.get("model") or "auto")
        try:
            resolved = self.model_registry.resolve_policy(model_req, model_policy)
        except ModelPolicyError as exc:
            return web.json_response(
                {"error": {"code": exc.code, "message": str(exc)}},
                status=exc.status,
            )
        effective_policy = model_policy if model_policy is not None else (
            {"mode": resolved.mode} if resolved.mode != "auto" else None
        )
        try:
            job, created = self.db.enqueue_with_status(
                endpoint="/v1/chat/completions",
                payload=payload,
                model_requested=model_req,
                priority=priority,
                client=client,
                task=task,
                group_id=group_id,
                idempotency_key=idempotency_key,
                model_policy=effective_policy,
                resolved_model=resolved.resolved_model,
                model_revision=resolved.model_revision,
            )
        except IdempotencyConflictError as exc:
            return web.json_response(
                {
                    "error": {
                        "code": "idempotency_conflict",
                        "message": str(exc),
                        "job_id": exc.job_id,
                    }
                },
                status=409,
            )
        if created:
            self.notify_work()
        return web.json_response(
            {
                "job_id": job.id,
                "status": job.status,
                "deduplicated": not created,
                "queue": self.db.stats(),
            },
            status=202 if created else 200,
        )

    async def handle_queue_list(self, request: web.Request) -> web.Response:
        limit = int(request.query.get("limit", "50"))
        status = request.query.get("status")
        return web.json_response({"stats": self.db.stats(), "jobs": self.db.list_jobs(limit=limit, status=status)})

    async def handle_queue_get(self, request: web.Request) -> web.Response:
        job_id = request.match_info["job_id"]
        job = self.db.get_job(job_id)
        if job is None:
            return web.json_response({"error": "Job not found"}, status=404)
        return web.json_response(
            {
                "id": job.id,
                "status": job.status,
                "priority": job.priority,
                "client": job.client,
                "task": job.task,
                "group_id": job.group_id,
                "idempotency_key": job.idempotency_key,
                "created_at": job.created_at,
                "updated_at": job.updated_at,
                "model_requested": job.model_requested,
                "model_policy": job.model_policy,
                "resolved_model": job.resolved_model,
                "model_revision": job.model_revision,
                "wait_reason": job.wait_reason,
                "started_at": job.started_at,
                "finished_at": job.finished_at,
                "attempts": job.attempts,
                "attempt_history": self.db.get_attempts(job.id),
                "error": job.error,
                "error_code": job.error_code,
                "error_retryable": job.error_retryable,
                "cancel_requested": job.cancel_requested,
                "provenance": job.provenance,
                "result": job.result,
            }
        )

    async def handle_queue_cancel(self, request: web.Request) -> web.Response:
        job_id = request.match_info["job_id"]
        outcome, status = self.db.request_cancel(job_id)
        if outcome == "not_found":
            return web.json_response({"cancelled": False, "job_id": job_id, "error": "Job not found"}, status=404)
        if outcome == "cancelled":
            self._abort_if_current(job_id)
            self._wake_waiter(job_id)
            return web.json_response({"cancelled": True, "status": "cancelled", "job_id": job_id}, status=200)
        return web.json_response({"cancelled": False, "status": status, "job_id": job_id}, status=200)

    async def handle_queue_cancel_group(self, request: web.Request) -> web.Response:
        group_id = request.match_info["group_id"]
        client = request.query.get("client")
        if not client and request.can_read_body:
            try:
                body = await request.json()
            except Exception:
                return web.json_response({"error": "Invalid JSON body"}, status=400)
            if not isinstance(body, dict):
                return web.json_response({"error": "Request body must be a JSON object"}, status=400)
            if "client" in body and body["client"] is not None:
                if not isinstance(body["client"], str):
                    return web.json_response({"error": "client must be a string"}, status=400)
                client = body["client"]
        norm_client = client or "legacy"
        cancelled_ids = self.db.cancel_group(norm_client, group_id)
        for job_id in cancelled_ids:
            self._abort_if_current(job_id)
            self._wake_waiter(job_id)
        return web.json_response(
            {
                "client": norm_client,
                "group_id": group_id,
                "cancelled_count": len(cancelled_ids),
                "cancelled_job_ids": cancelled_ids,
            },
            status=200,
        )

    def _load_admin_token(self) -> str | None:
        token_file = self.cfg.get("server", {}).get("admin_token_file")
        if not token_file:
            return None
        try:
            with open(token_file, "r", encoding="utf-8") as f:
                return f.read().strip()
        except OSError:
            return ""

    def _is_admin_authorized(self, request: web.Request) -> bool:
        expected = self._load_admin_token()
        if expected is None:
            return True
        if expected == "":
            # Fail closed when admin_token_file is configured but unreadable/empty.
            return False
        provided = request.headers.get("X-Admin-Token", "").strip()
        if not provided:
            auth = request.headers.get("Authorization", "").strip()
            if auth.lower().startswith("bearer "):
                provided = auth[7:].strip()
        return bool(provided) and hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))

    async def handle_capabilities(self, request: web.Request) -> web.Response:
        return web.json_response(
            self.model_registry.capabilities_payload(backend_mode=self.governor.backend.mode)
        )

    async def handle_status(self, request: web.Request) -> web.Response:
        if not self._is_admin_authorized(request):
            return web.json_response({"error": {"code": "unauthorized", "message": "Invalid or missing admin token"}}, status=401)
        m = self.governor.last_metrics or self.governor.sample_metrics()
        return web.json_response(
            {
                "override": self.governor.override,
                "coding_context": self.governor.coding_context,
                "active_coding_context": self.governor.active_coding_context,
                "effective_state": self.governor.effective_state,
                "state_reason": self.governor.state_reason,
                "loaded_model": self.governor.active_alias,
                "active_profile": self.governor.active_profile,
                "current_job_id": self._current_job_id,
                "queue": self.db.stats(),
                "metrics": {
                    "idle_seconds": m.idle_seconds,
                    "gpu_util_percent": m.gpu_util_percent,
                    "vram_total_mb": m.vram_total_mb,
                    "vram_used_mb": m.vram_used_mb,
                    "external_vram_mb": m.external_vram_mb,
                    "gpu_power_w": m.gpu_power_w,
                    "blocklist_hits": m.blocklist_hits,
                },
            }
        )

    async def handle_set_mode(self, request: web.Request) -> web.Response:
        if not self._is_admin_authorized(request):
            return web.json_response({"error": {"code": "unauthorized", "message": "Invalid or missing admin token"}}, status=401)
        try:
            body = await request.json()
            mode = body["override"]
            self.governor.set_override(mode, body.get("coding_context"))
            self.notify_work()
            result = {"override": self.governor.override}
            if mode == "coding":
                key = self.governor.coding_context
                result["coding_context"] = key
                if key in CODING_CONTEXTS:
                    result["coding_context_label"] = CODING_CONTEXTS[key].label
            return web.json_response(result)
        except Exception as exc:
            return web.json_response({"error": str(exc)}, status=400)


def start_tray_icon(
    proxy: LocalAIProxy,
    loop: asyncio.AbstractEventLoop,
    dashboard_url: str,
) -> threading.Thread | None:
    """Launch a Windows system tray icon to monitor and override governor state."""
    try:
        import pystray
        from PIL import Image, ImageDraw
    except Exception as exc:
        log.warning("Tray icon disabled (%s)", exc)
        return None

    def make_icon(color: str) -> Image.Image:
        img = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)
        draw.ellipse((6, 6, 58, 58), fill=color, outline="#ffffff", width=3)
        return img

    colors = {
        "full": "#3fb950",
        "coding": "#58a6ff",
        "low": "#d29922",
        "paused": "#f85149",
    }

    def set_mode_cb(mode: str, context: str | None = None):
        def _inner(icon, item):
            loop.call_soon_threadsafe(proxy.governor.set_override, mode, context)
            loop.call_soon_threadsafe(proxy.notify_work)
        return _inner

    def context_item(key: str):
        return pystray.MenuItem(
            CODING_CONTEXTS[key].label, set_mode_cb("coding", key),
            checked=lambda item: proxy.governor.coding_context == key, radio=True,
        )

    tray_stopping = threading.Event()

    def quit_cb(icon, item):
        tray_stopping.set()
        icon.stop()
        loop.call_soon_threadsafe(loop.stop)

    menu = pystray.Menu(
        pystray.MenuItem("Mode: Auto", set_mode_cb("auto"), checked=lambda item: proxy.governor.override == "auto"),
        pystray.MenuItem("Mode: Coding", set_mode_cb("coding"), checked=lambda item: proxy.governor.override == "coding"),
        pystray.MenuItem("Coding context", pystray.Menu(*(context_item(key) for key in CODING_CONTEXTS))),
        pystray.MenuItem("Force Full (GPU)", set_mode_cb("full"), checked=lambda item: proxy.governor.override == "full"),
        pystray.MenuItem("Force Low (4B CPU)", set_mode_cb("low"), checked=lambda item: proxy.governor.override == "low"),
        pystray.MenuItem("Pause & Free VRAM", set_mode_cb("paused"), checked=lambda item: proxy.governor.override == "paused"),
        pystray.Menu.SEPARATOR,
        pystray.MenuItem("Open Dashboard", lambda icon, item: webbrowser.open(dashboard_url)),
        pystray.MenuItem("Quit", quit_cb),
    )
    icon = pystray.Icon("idlellm", make_icon(colors["paused"]), "idlellm", menu)

    def _updater(icon) -> None:
        icon.visible = True
        last_state = None
        while icon.visible and not tray_stopping.is_set():
            st = proxy.governor.effective_state
            mode = proxy.governor.override
            context = proxy.governor.coding_context
            q = proxy.db.stats()["queued"]
            selection = f"coding {context}" if mode == "coding" else mode
            icon.title = f"idlellm: {st.upper()} ({selection}) | Queue: {q}"
            if (st, mode, context) != last_state:
                icon.icon = make_icon(colors.get(st, "#8b949e"))
                icon.update_menu()
                last_state = (st, mode, context)
            tray_stopping.wait(2)

    t = threading.Thread(target=icon.run, kwargs={"setup": _updater}, daemon=True)
    t.start()
    return t


def load_config(path: str) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> None:
    parser = argparse.ArgumentParser(description="idlellm — Resource-aware local LLM queue & proxy")
    parser.add_argument("--config", default=r"D:\idlellm\config.yaml")
    parser.add_argument("--no-tray", action="store_true", help="Disable Windows system tray icon")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    cfg = load_config(args.config)
    proxy = LocalAIProxy(cfg)

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    app = proxy.build_app()
    runner = web.AppRunner(app)

    host = cfg["server"]["host"]
    port = int(cfg["server"]["port"])
    dashboard_url = f"http://{host}:{port}/"

    async def _start() -> None:
        await runner.setup()
        site = web.TCPSite(runner, host, port)
        await site.start()
        log.info("idlellm proxy listening on http://%s:%d/v1 (dashboard: %s)", host, port, dashboard_url)

    loop.run_until_complete(_start())

    if not args.no_tray:
        start_tray_icon(proxy, loop, dashboard_url)

    def _handle_sig(*_: Any) -> None:
        loop.call_soon_threadsafe(loop.stop)

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _handle_sig)
        except Exception:
            pass

    try:
        loop.run_forever()
    finally:
        loop.run_until_complete(runner.cleanup())
        loop.close()


if __name__ == "__main__":
    main()
