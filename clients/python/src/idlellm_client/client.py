"""Stdlib-only HTTP client for idlellm's persistent queue and capabilities API."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

TERMINAL_STATUSES = frozenset({"completed", "failed", "cancelled"})
_TRANSIENT_HTTP_STATUSES = frozenset({502, 503, 504})


class IdleLLMError(Exception):
    """Base error raised for idlellm API or transport failures."""

    def __init__(
        self,
        message: str,
        *,
        status: int | None = None,
        code: str | None = None,
        body: Any = None,
    ) -> None:
        self.status = status
        self.code = code
        self.body = body
        super().__init__(message)


class IdempotencyConflictError(IdleLLMError):
    """Raised when an idempotency key is reused with a different payload (HTTP 409)."""


class JobNotFoundError(IdleLLMError):
    """Raised when a requested job ID does not exist (HTTP 404)."""


class ModelPolicyError(IdleLLMError):
    """Raised when a model_policy cannot be resolved (HTTP 400/404/422)."""


class UnauthorizedError(IdleLLMError):
    """Raised when an admin token is missing or invalid (HTTP 401)."""


class PollTimeoutError(IdleLLMError):
    """Raised when wait_for_job exceeds the caller timeout."""


class IdleLLMClient:
    """Minimal stdlib-only client for the idlellm local HTTP API."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8080",
        *,
        client: str = "default",
        timeout: float = 30.0,
        admin_token: str | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.client = client
        self.timeout = timeout
        self.admin_token = admin_token

    def _headers(self, *, json_body: bool = False) -> dict[str, str]:
        headers: dict[str, str] = {"Accept": "application/json"}
        if json_body:
            headers["Content-Type"] = "application/json"
        if self.admin_token:
            headers["X-Admin-Token"] = self.admin_token
        return headers

    def _request(
        self,
        method: str,
        path: str,
        *,
        body: dict[str, Any] | None = None,
        is_job_lookup: bool = False,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=data,
            headers=self._headers(json_body=body is not None),
            method=method,
        )
        effective_timeout = self.timeout if timeout is None else timeout
        try:
            with urllib.request.urlopen(req, timeout=effective_timeout) as resp:
                raw = resp.read().decode("utf-8")
                try:
                    return json.loads(raw) if raw else {}
                except json.JSONDecodeError as exc:
                    raise IdleLLMError(f"Malformed JSON response from {self.base_url}{path}: {exc}") from exc
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8", errors="replace")
            try:
                parsed: Any = json.loads(raw)
            except json.JSONDecodeError:
                parsed = {"error": raw}
            err_obj = parsed.get("error") if isinstance(parsed, dict) else None
            code = err_obj.get("code") if isinstance(err_obj, dict) else None
            msg = (
                err_obj.get("message")
                if isinstance(err_obj, dict) and err_obj.get("message")
                else (err_obj if isinstance(err_obj, str) else raw or f"HTTP {exc.code}")
            )
            if exc.code == 401:
                raise UnauthorizedError(msg, status=401, code=code or "unauthorized", body=parsed) from exc
            if exc.code == 409 or code == "idempotency_conflict":
                raise IdempotencyConflictError(msg, status=exc.code, code=code, body=parsed) from exc
            if code in ("model_not_found", "model_revision_missing", "invalid_model_policy") or exc.code == 422:
                raise ModelPolicyError(msg, status=exc.code, code=code, body=parsed) from exc
            if exc.code == 404 and is_job_lookup:
                raise JobNotFoundError(msg, status=404, code=code or "not_found", body=parsed) from exc
            raise IdleLLMError(msg, status=exc.code, code=code, body=parsed) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise IdleLLMError(f"Transport error talking to {self.base_url}: {exc}") from exc

    def capabilities(self) -> dict[str, Any]:
        """Fetch service and model capabilities (works while paused/unloaded)."""
        return self._request("GET", "/capabilities")

    def submit(
        self,
        payload: dict[str, Any],
        *,
        priority: int = 0,
        client: str | None = None,
        task: str | None = None,
        group_id: str | None = None,
        idempotency_key: str | None = None,
        model_policy: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Submit a durable job to `POST /queue/submit`."""
        body: dict[str, Any] = {
            "client": self.client if client is None else client,
            "priority": priority,
            "payload": payload,
        }
        if task is not None:
            body["task"] = task
        if group_id is not None:
            body["group_id"] = group_id
        if idempotency_key is not None:
            body["idempotency_key"] = idempotency_key
        if model_policy is not None:
            body["model_policy"] = model_policy
        return self._request("POST", "/queue/submit", body=body)

    def get_job(self, job_id: str, *, timeout: float | None = None) -> dict[str, Any]:
        """Fetch current job state, result, error metadata, and provenance."""
        safe_id = urllib.parse.quote(job_id, safe="")
        return self._request("GET", f"/queue/jobs/{safe_id}", is_job_lookup=True, timeout=timeout)

    def cancel_job(self, job_id: str) -> dict[str, Any]:
        """Request best-effort immediate cancellation of a queued or running job."""
        safe_id = urllib.parse.quote(job_id, safe="")
        return self._request("DELETE", f"/queue/jobs/{safe_id}", is_job_lookup=True)

    def cancel_group(self, group_id: str, *, client: str | None = None) -> dict[str, Any]:
        """Cancel all queued and running jobs belonging to `(client, group_id)`."""
        safe_group = urllib.parse.quote(group_id, safe="")
        norm_client = urllib.parse.quote(self.client if client is None else client, safe="")
        return self._request("DELETE", f"/queue/groups/{safe_group}?client={norm_client}")

    def wait_for_job(
        self,
        job_id: str,
        *,
        poll_interval: float = 0.5,
        max_interval: float = 5.0,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        """Poll `get_job(job_id)` with exponential backoff until a terminal state.

        Transient polling failures (connection drop, restart, timeout, 502/503/504)
        are retried safely without resubmitting the job.
        """
        deadline = (time.monotonic() + timeout) if timeout is not None else None
        base_delay = min(max(0.01, max_interval), max(0.01, poll_interval))
        delay = base_delay
        while True:
            req_timeout = self.timeout
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise PollTimeoutError(f"Timed out waiting for job {job_id}")
                req_timeout = min(self.timeout, remaining)
            try:
                job = self.get_job(job_id, timeout=req_timeout)
                if job.get("status") in TERMINAL_STATUSES:
                    return job
                delay = base_delay
            except (JobNotFoundError, UnauthorizedError):
                raise
            except IdleLLMError as exc:
                if exc.status is not None and exc.status not in _TRANSIENT_HTTP_STATUSES:
                    raise
                delay = min(max(0.01, max_interval), delay * 2.0)

            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise PollTimeoutError(f"Timed out waiting for job {job_id}")
                time.sleep(min(delay, remaining))
            else:
                time.sleep(delay)
